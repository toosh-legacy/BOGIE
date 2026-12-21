# Generative design: a conditional VAE that proposes rovers

Code: `src/rover_sim/ml/generative.py` · tests: `tests/test_generative.py` · evaluation: `scripts/ml/generative_eval.py`
· CLI: `rover-sim generate --mission europa_ice_v1 --guided`

## What we built

A generative model that, given a mission, proposes new rover designs. The simulator then checks every
one. The model is a **conditional variational autoencoder (cVAE)**:

```
condition c = [ 12 mission features | success_frac | quality ]
encoder  q(z | x, c):  [10 one-hot part slots | 2 knobs | c] -> MLP -> mu, log sigma^2   (z: 16 dims)
decoder  p(x | z, c):  [z | c] -> MLP -> 10 softmax heads (one per slot, over that slot's 21-22 parts)
                                      + 2 knob means in [0, 1]
                                      + 4 wheel attributes (mass, diameter, width, grip; log-scaled)
```

The generation pipeline in `generate(gen, mission, n, cat, temperature, guidance)` runs these steps:

1. **Sample.** Draw z ~ N(0, I), with c = (this mission, success = 1, quality = 0.9).
2. **Decode.** Draw each slot from softmax(logits / T) using the Gumbel-max trick. Knobs are the predicted mean plus a little noise.
3. **Repair.** If a design breaks a compatibility rule, `search.repair` swaps a part in one slot at a time, guided by the violation.
4. **Dedupe** by design hash. Resample until there are enough unique designs.
5. **Guidance (optional).** Draw 8x as many candidates, rank them by the surrogate ensemble's pessimistic score (mean − k·σ), and keep the top n.
6. **Verify. This step always runs.** `simulate_batch` on every returned design, on each requested terrain seed.

A design only counts as a result if the simulator says it works.

**Novel parts mode** (`novel_parts="wheel"`). The decoder also has a small attribute head that predicts
the selected wheel's continuous attributes. In this mode those predictions (plus noise scaled by T)
become a brand-new `Wheel` part, clipped to the real-hardware envelope (`synthetic.field_bounds`,
±10%) and added to a copy of the catalog (`catalog.with_parts(..., "gen")`). The simulator checks
these wheels like any other part. The surrogate has never seen them, so guidance scores them as their
nearest catalog "parent" wheel.

The checkpoint is saved to `runs/models/generative/<version>/` and holds `cvae.pt`, `model.json`
(config, catalog version, training missions, loss curve, active units) and `train_idx.npy` (training
designs, used for novelty). It also holds `surrogate_<rows>/`, the ensemble used for guidance.

## Concepts

**Autoencoder → VAE.** An autoencoder squeezes x through a small code z and reconstructs it. A VAE
makes z *probabilistic*. The encoder outputs a Gaussian q(z|x) and not a single point, and training
pushes q(z|x) towards a fixed prior N(0, I). After training, you can sample z from the prior,
decode it, and get new, plausible x. That is the "generative" part.

**ELBO.** We would like to maximise log p(x), but it is intractable. The evidence lower bound is
`E_q[log p(x|z)] − KL(q(z|x) || p(z))`. The first term is *reconstruction* (here: per-slot
cross-entropy + knob MSE + wheel-attribute MSE). The second keeps the codes close to the prior so the
prior is a good place to sample from. We minimise −ELBO.

**KL divergence.** It measures how far one distribution is from another. For a diagonal Gaussian
against N(0, I) it has a closed form: `0.5 Σ (μ² + σ² − 1 − log σ²)`.

**Reparameterisation trick.** z = μ + σ·ε with ε ~ N(0, I). The randomness sits in ε, so gradients
flow through μ and σ. (We draw ε on the CPU and move it to the device, which keeps DirectML happy.)

**Conditional generation.** Both encoder and decoder see c. The model learns p(x | c), so changing c
changes what comes out. Our c includes the *outcome* (success fraction across 3 terrain seeds, and
the score percentile within the mission). The model therefore learns from failures as well: it learns
what failures look like, and at sampling time we ask for the successful region. `cvae_ask_fail` in the
evaluation (c = success 0, quality 0.1) is the sanity check. If the conditioning did nothing, it would
match plain `cvae`. It is much worse, which shows the model does use c.

**Categorical decoding and temperature.** Each slot is a softmax over that slot's parts. Gumbel-max
(argmax of logits/T + Gumbel noise) draws exactly from softmax(logits/T). T → 0 always takes the
most likely part. Large T approaches uniform. We train with plain cross-entropy, which is exact for
categorical outputs. Gumbel-*softmax* (the differentiable relaxation) would only be needed if
gradients had to flow *through* the sampled parts, for example to optimise z against a surrogate.

**Posterior collapse.** With a strong conditioning signal, the decoder can learn to ignore z. KL then
drops to 0 and every sample for a mission looks the same. We use two countermeasures. **KL warm-up**
ramps β from 0 to 1 over the first 30% of training. **Free bits** means each latent dimension's first
0.02 nats of KL go unpenalised. We report **active units**: latent dimensions whose posterior mean
varies across the data (variance > 0.01).

**Why verify.** The cVAE learned from simulator labels, but it can still produce combinations it has
never seen. Mixing parts that each look good can fail in a new way, and repair can change the
design. The surrogate is a second model, with its own blind spots. Only the simulator is the ground
truth here, so every number in the results is a *simulated* outcome. None are predictions.

## Decisions

| decision | why |
|---|---|
| cVAE, not GAN / diffusion | Small, discrete, structured design (10 categorical slots + 2 scalars). VAEs train stably on CPU in minutes, give a latent space you can sample and search, and handle categorical outputs with plain cross-entropy. A diffusion model over a 223-dim one-hot vector would be overkill for 220k rows. |
| Outcome in the condition, plus weighted resampling | Throwing failures away wastes about 70% of the corpus. Conditioning on outcome uses every row. The weights `1 + 3·success_frac + 3·quality·success_frac` give the high-quality region more capacity. |
| Quality is a percentile *within mission* | Raw scores differ across missions. A percentile means "quality 0.9" asks for the same thing everywhere, including a mission the model has never seen. |
| Repair after decoding | The cVAE has no hard constraints. `search.repair` already fixes violations by swapping slots, and we report validity *before* repair so the model gets no credit for it. |
| Guidance = rank by mean − k·σ | Cheap and robust. A pessimistic score avoids designs the surrogate is merely unsure about. Latent-space gradient optimisation was left out because it adds a second failure mode (adversarial z) for little gain at this scale. |
| Hold out a whole mission (Titan) | Tests whether the mission-feature conditioning *generalises*, rather than looking up one of the 10 missions the model has seen. The surrogate used for guidance is also trained without Titan. |
| Device | `rover_sim.ml.device.torch_device()` for training. Only Linear / ReLU / LayerNorm / log-softmax, and every random draw happens on the CPU (numpy), so the same code runs on CPU, CUDA or DirectML. |

## Results

`python scripts/ml/generative_eval.py` (seeded; 3 repetitions; 200 proposed designs per method per
mission, each simulated on terrain seeds 0, 1, 2; the cVAE trained on 200k designs from 10
missions, Titan held out). Full numbers: `runs/summaries/generative_eval.json`, figure:
`runs/summaries/generative_eval.png`.

| mission | method | success (seed 0) | robust | top-10 | mean | valid | 1st | nn-Ham | diversity |
|---|---|---|---|---|---|---|---|---|---|
| mars_jezero_delta | random | 0.43 | **0.11** | 0.922 | 0.344 | 0.06 | 2.0 | 4.32 | 0.94 |
| mars_jezero_delta | random+surrogate | 1.00 | **0.51** | 0.950 | 0.787 | 0.06 | 1.0 | 4.25 | 0.91 |
| mars_jezero_delta | cvae | 0.87 | **0.56** | 0.935 | 0.690 | 0.84 | 1.0 | 3.96 | 0.91 |
| mars_jezero_delta | cvae+surrogate | 1.00 | **0.88** | 0.949 | 0.884 | 0.80 | 1.0 | 3.97 | 0.88 |
| mars_jezero_delta | cvae_novel_wheel | 1.00 | **0.79** | 0.949 | 0.858 | 0.80 | 1.0 | 3.95 | 0.89 |
| mars_jezero_delta | ga | 0.81 | **0.10** | 0.900 | 0.569 | – | 2.0 | 4.28 | 0.78 |
| mars_jezero_delta | cvae_ask_fail | 0.23 | **0.07** | 0.885 | 0.204 | 0.64 | 9.3 | 4.05 | 0.93 |
| mars_global_storm | random | 0.33 | **0.33** | 0.951 | 0.386 | 0.06 | 2.0 | 4.32 | 0.94 |
| mars_global_storm | random+surrogate | 0.99 | **0.99** | 0.965 | 0.927 | 0.06 | 1.0 | 4.24 | 0.91 |
| mars_global_storm | cvae | 0.74 | **0.74** | 0.956 | 0.742 | 0.80 | 1.0 | 3.83 | 0.91 |
| mars_global_storm | cvae+surrogate | 1.00 | **1.00** | 0.961 | 0.935 | 0.80 | 1.0 | 4.01 | 0.89 |
| mars_global_storm | cvae_novel_wheel | 1.00 | **1.00** | 0.962 | 0.936 | 0.81 | 1.0 | 3.98 | 0.90 |
| mars_global_storm | ga | 0.70 | **0.67** | 0.973 | 0.700 | – | 2.0 | 4.26 | 0.81 |
| mars_global_storm | cvae_ask_fail | 0.14 | **0.14** | 0.941 | 0.203 | 0.65 | 5.3 | 4.07 | 0.94 |
| europa_ice | random | 0.50 | **0.50** | 0.932 | 0.562 | 0.03 | 1.7 | 4.22 | 0.92 |
| europa_ice | random+surrogate | 1.00 | **1.00** | 0.937 | 0.884 | 0.03 | 1.0 | 4.18 | 0.90 |
| europa_ice | cvae | 0.92 | **0.92** | 0.941 | 0.876 | 0.89 | 1.0 | 3.40 | 0.86 |
| europa_ice | cvae+surrogate | 1.00 | **1.00** | 0.942 | 0.926 | 0.87 | 1.0 | 3.22 | 0.79 |
| europa_ice | cvae_novel_wheel | 1.00 | **1.00** | 0.942 | 0.927 | 0.89 | 1.0 | 3.19 | 0.80 |
| europa_ice | ga | 0.82 | **0.80** | 0.944 | 0.788 | – | 1.7 | 4.02 | 0.78 |
| europa_ice | cvae_ask_fail | 0.30 | **0.29** | 0.926 | 0.437 | 0.86 | 3.3 | 3.99 | 0.91 |
| lunar_south_pole | random | 0.45 | **0.25** | 0.947 | 0.453 | 0.05 | 2.3 | 4.32 | 0.94 |
| lunar_south_pole | random+surrogate | 0.86 | **0.61** | 0.965 | 0.813 | 0.05 | 1.0 | 4.21 | 0.91 |
| lunar_south_pole | cvae | 0.73 | **0.48** | 0.956 | 0.705 | 0.77 | 1.0 | 3.88 | 0.91 |
| lunar_south_pole | cvae+surrogate | 0.85 | **0.62** | 0.958 | 0.827 | 0.77 | 1.0 | 3.82 | 0.88 |
| lunar_south_pole | cvae_novel_wheel | 0.86 | **0.65** | 0.961 | 0.834 | 0.77 | 1.3 | 3.88 | 0.89 |
| lunar_south_pole | ga | 0.69 | **0.41** | 0.969 | 0.658 | – | 2.3 | 4.30 | 0.85 |
| lunar_south_pole | cvae_ask_fail | 0.29 | **0.14** | 0.927 | 0.315 | 0.61 | 1.3 | 4.04 | 0.93 |
| titan_dunes (held out) | random | 0.25 | **0.23** | 0.951 | 0.397 | 0.03 | 8.7 | 4.22 | 0.92 |
| titan_dunes (held out) | random+surrogate | 0.35 | **0.33** | 0.938 | 0.477 | 0.03 | 2.7 | 4.17 | 0.90 |
| titan_dunes (held out) | cvae | 0.34 | **0.31** | 0.945 | 0.512 | 0.84 | 3.0 | 3.44 | 0.86 |
| titan_dunes (held out) | cvae+surrogate | 0.29 | **0.25** | 0.941 | 0.514 | 0.82 | 3.3 | 2.95 | 0.75 |
| titan_dunes (held out) | cvae_novel_wheel | 0.29 | **0.26** | 0.941 | 0.505 | 0.83 | 3.0 | 3.01 | 0.76 |
| titan_dunes (held out) | ga | 0.63 | **0.56** | 0.967 | 0.678 | – | 8.7 | 4.25 | 0.80 |
| titan_dunes (held out) | cvae_ask_fail | 0.29 | **0.27** | 0.951 | 0.410 | 0.72 | 2.0 | 3.96 | 0.91 |

Temperature sweep (cVAE, unguided, mars_jezero_delta, 200 designs):

| T | robust | top-10 | valid before repair | diversity |
|---|---|---|---|---|
| 0.3 | 0.81 | 0.934 | 0.93 | 0.86 |
| 0.7 | 0.72 | 0.935 | 0.88 | 0.90 |
| 1.0 | 0.56 | 0.929 | 0.83 | 0.91 |
| 1.5 | 0.48 | 0.936 | 0.73 | 0.92 |
| 2.5 | 0.24 | 0.928 | 0.52 | 0.93 |

Column guide: *robust* = fraction of the 200 designs that succeed on all 3 terrain seeds · *top-10*
= mean of the 10 best seed-averaged scores · *valid* = fraction of raw decoded designs passing every
compatibility rule before repair (random = the fraction of uniform random designs that are valid) ·
*1st* = proposals simulated before the first success, in proposal order · *nn-Ham* = mean number of
slots differing from the nearest training design · *novel* = part combination not in the cVAE
training set (knobs ignored).

Training: 200,000 designs from 10 missions, 30 epochs, 119 s on CPU. Final reconstruction loss was
23.8 nats and KL 2.8 nats. All 16 latent dims pass the variance > 0.01 test, but the total KL is
small. Most of the structure comes from the condition. z carries only a few nats (mild, not total,
posterior collapse).

### What the numbers say

- **On the 4 missions it was trained on, the cVAE alone roughly doubles robust success over random
  valid designs.** Jezero went from 0.11 to 0.56, Global Storm from 0.33 to 0.74, Europa from 0.50
  to 0.92 and Lunar South Pole from 0.25 to 0.48. Its raw samples pass every compatibility rule
  77–89% of the time. For uniform random designs the figure is 3–6%.
- **The best method is cVAE + surrogate ranking.** Robust success is 0.88 / 1.00 / 1.00 / 0.62.
  The `random+surrogate` ablation is strong: it ties on Global Storm, Europa and Lunar. The cVAE's
  real gain over it shows on Jezero (0.51 → 0.88), the hardest of the four.
- **Conditioning works.** If you ask for failures (`cvae_ask_fail`), robust success drops to
  0.07–0.29.
- **Novel wheels work.** Designs carrying a newly invented wheel do about as well as catalog-only
  guided designs (0.79 / 1.00 / 1.00 / 0.65).
- **GA gives the best single designs, the cVAE gives many good designs.** GA's top-10 score is
  highest on 4 of 5 missions. But GA optimises against terrain seed 0, so its designs generalise
  poorly to other seeds (Jezero: 0.81 succeed on seed 0, only 0.10 on all three).
- **Held-out Titan is the honest limit.** The unguided cVAE beats random only slightly (0.31 vs 0.23
  robust). Surrogate guidance *hurts* there (0.25), because the surrogate never saw Titan either.
  GA, which queries the simulator directly, wins clearly (0.56). Learned models do not replace
  simulator-in-the-loop search for a new environment.
- **Temperature trades quality for diversity.** Going from T = 0.3 to 2.5, robust success falls
  from 0.81 to 0.25 and validity from 0.93 to 0.52, while diversity rises from 0.86 to 0.93.
- **Novelty is about 1.0 for every method,** including random, so it says little here. The cVAE's
  designs sit closer to the training data (3.6–3.7 differing slots to the nearest training design,
  against 4.2–4.3 for random and GA). The model is creative *near* what it knows to work.

## Upgrades: latent optimisation, unseen missions, few-shot adaptation

Run: `python scripts/ml/generative_eval.py --upgrades` (~11 min on CPU), results under `"upgrades"` in
`runs/summaries/generative_eval.json`, plot `generative_eval_upgrades.png`. **Two** missions
(titan_dunes_v1, earth_atacama_analog_v1) are held out of the cVAE *and* the surrogate. Every method
gets 200 designs per mission, each simulated on terrain seeds 0, 1, 2. 2 repetitions (± = std).
The surrogate is calibrated with normalized conformal prediction (`docs/learning/calibration.md`)
on a hash-separated 15 % split of the training missions.

**What was added**

* `latent_search()`: instead of *sampling* z ~ N(0, I) and filtering, *optimise* z for the mission.
  It uses a cross-entropy method, which is a diagonal-covariance cousin of CMA-ES: sample 128 z around a
  mean, decode each one deterministically (argmax per slot), repair it, score it with the surrogate's
  **conformal lower bound** (α = 0.1) minus a small prior penalty 0.02·mean(z²), then move the mean and
  std toward the top 20 %. It runs 8 restarts × 8 iterations, about 8 000 surrogate calls and **0 simulator
  calls**. The best 200 designs from the archive (at most 2 per part combination) are then simulated.
  It is gradient-free because the decoder output passes through argmax and a discrete repair step, so
  there is no useful gradient from z to the score.
* `SurrogateGuidance(..., alpha=0.1)`: ranks cVAE samples by the calibrated lower bound instead of mean − 1σ.
* `CVAEConfig.mf_noise / mf_dropout`: during training, jitter the 12 mission features with Gaussian
  noise (0.1) and zero the whole vector for 15 % of rows. The aim is a decoder that does not memorise 10 points.
* `DesignGenerator.finetune()` and `Ensemble.finetune()`: few-shot adaptation. Simulate N random
  designs on the new mission, then fine-tune a *copy* of the cVAE (40×10 steps, lr 5e-4) and of the
  surrogate on them. Each batch is half new rows and half replayed training rows so the models do not
  forget. Then generate 200 − N guided designs. **The N random designs count toward the 200 budget**
  and are included in the metrics.

| mission | method | robust success | top-10 | diversity |
|---|---|---|---|---|
| jezero (trained) | random | 0.12 | 0.923 | 0.94 |
| | cvae + surrogate (mean − σ) | 0.85 | 0.950 | 0.88 |
| | cvae + surrogate (conformal LB) | 0.83 | 0.950 | 0.89 |
| | **cvae latent optimisation** | **0.95** | 0.952 | 0.70 |
| lunar south pole (trained) | random | 0.24 | 0.949 | 0.94 |
| | cvae + surrogate (mean − σ) | 0.59 | 0.961 | 0.89 |
| | cvae + surrogate (conformal LB) | 0.59 | 0.962 | 0.89 |
| | **cvae latent optimisation** | **0.64** | 0.959 | 0.66 |
| **titan dunes (held out)** | random | 0.23 | 0.951 | 0.92 |
| | GA on the simulator | 0.58 | 0.970 | 0.78 |
| | cvae (no augmentation) | 0.34 | 0.946 | 0.87 |
| | cvae_aug | 0.31 | 0.942 | 0.88 |
| | cvae_aug + conformal LB | 0.37 | 0.940 | 0.85 |
| | **cvae_aug latent optimisation (zero-shot)** | **0.77** | 0.938 | 0.54 |
| | few-shot N=50 (150 generated: 0.88) | 0.74 | 0.954 | 0.83 |
| | few-shot N=100 (100 generated: 0.96) | 0.64 | 0.953 | 0.89 |
| **atacama (held out)** | random | 0.06 | 0.816 | 0.95 |
| | GA on the simulator | 0.09 | 0.936 | 0.85 |
| | cvae (no augmentation) | 0.07 | 0.835 | 0.92 |
| | cvae_aug | 0.01 | 0.580 | 0.92 |
| | cvae_aug + conformal LB | 0.00 | 0.285 | 0.91 |
| | cvae_aug latent optimisation (zero-shot) | 0.00 | 0.184 | 0.67 |
| | **few-shot N=50** (150 generated: 0.68) | **0.53 ± 0.16** | 0.869 | 0.71 |
| | few-shot N=100 (100 generated: 0.71) | 0.38 | 0.896 | 0.88 |

**What the numbers say**

- **Latent optimisation is the strongest in-distribution method.** On jezero it removes two thirds of
  the remaining failures (robust 0.85 → 0.95) at the same simulator budget, and it gains 0.05 on lunar
  south pole. The cost is diversity (0.88 → 0.66–0.70): the search converges on a few good regions.
- **The conformal lower bound did not beat mean − 1σ as a ranking.** The robust rates were 0.83 vs 0.85
  and 0.59 vs 0.59. With normalized conformal the bound is μ − q(σ + ε), which is close to the same
  ranking with a different κ. Its value is that the number now *means* something (a 90 % bound), not a
  better ordering.
- **Titan (held out): zero-shot latent optimisation reached 0.77**, ahead of GA (0.58), which queries the
  simulator directly, and 3× random. This is where the surrogate's mission features still extrapolate
  sensibly.
- **Atacama (held out): every zero-shot learned method failed** (≤ 0.07). The surrogate-guided ones failed
  hardest (0.00): the surrogate is *confidently wrong* about this mission, and calibration measured on
  other missions does not transfer (see the 0.79 shift coverage in calibration.md). Optimising harder
  against a wrong model makes things worse.
- **Few-shot adaptation is what makes unseen missions work.** With 50 real simulations on the new mission,
  Atacama went from 0.07 to **0.53** robust success over the full 200 budget. The 150 generated designs
  alone reached 0.68, against GA's 0.09 with the same budget. On Titan the generated part reached
  0.88 (N=50) and 0.96 (N=100). N=50 beats N=100 on the *total* budget because the N random designs
  are mostly failures (random robust success is 0.06–0.23). The best N is a budget trade-off. Atacama's
  N=50 result varies a lot between repetitions (± 0.16).
- **Mission-feature augmentation did not help** (Titan 0.34 → 0.31, Atacama 0.07 → 0.01). Ten training
  missions are too few points for noise around them to teach the decoder what an 11th looks like. This
  is a negative result, kept in the code and the table.

## From proposal to CAD to physics

Code: `src/rover_sim/fidelity/design_pipeline.py` · `geometry.cad.feasibility` · CLI
`rover-sim generate --cad [--cad-filter] [--mujoco] --out DIR` · script `scripts/ml/generative_cad_eval.py`
· result `runs/summaries/generative_cad.{json,png}`.

The cVAE's proposals used to stop at the fast simulator. Now each one can go through every tier:
the fast simulator on 3 terrain seeds, an OpenCascade B-rep built from the same layout with
go/no-go CAD checks, a MuJoCo drive of the CAD-built rover over the route's hardest 12 m window,
and STEP/GLB export of the survivors. See `docs/learning/cad_physics.md` for what the CAD checks
test.

CAD verdicts also feed back into generation. `generate(..., accept=CadFeasibilityFilter())` walks
the ranked pool and builds solids lazily, rejecting infeasible proposals and sampling more until it
has `n` feasible designs. `LearnedCadFilter` is a cheap logistic screen on layout features
(tyre-to-body gap, body height above the tyres, tyre spacing, RTG, suspension) fitted to CAD verdicts.

Results on Jezero (real route), steep traverse and lunar south pole, 40 designs per arm and mission
(`generative_cad.json`; MuJoCo drives capped at 15 per arm and mission, so for the cVAE arms the
survival rate counts undriven eligible designs at the driven pass rate):

| Arm (3 missions × 40 designs) | Fast sim: robust success | CAD feasible | Fast-sim successes failing CAD | MuJoCo pass (hardest 12 m window) | End-to-end survival |
|---|---|---|---|---|---|
| Random valid designs | 7.5% | 84.2% | 2 / 9 | 5 / 7 | 4.2% |
| cVAE + surrogate ranking | 85.0% | 99.2% | 1 / 102 | 34 / 45 | 61.0% |
| cVAE + surrogate ranking + CAD filter | 85.0% | 100% | 0 / 102 | 34 / 45 | 61.4% |

![Generate, CAD, MuJoCo](../../runs/summaries/generative_cad.png)

- **The cVAE already proposes buildable rovers.** 119 of its 120 guided proposals passed CAD, against
  101 of 120 random valid designs. The one failure (steep traverse) had its body overlapping the
  tyres, and the fast simulator had passed it on all three seeds.
- **So the CAD filter costs little and changes little here:** 121 CAD checks for 120 accepted designs
  (1.008 per design). It matters for sources that propose infeasible layouts more often (random,
  GA mutation, novel parts).
- **MuJoCo is the tier that bites.** 11 of 45 guided designs that passed both the fast simulator and
  CAD failed the dynamic drive: 4 high-centred on Jezero's rockiest window, 7 tipped on the steep
  traverse. All 15 lunar drives passed. This is the same fidelity gap the multi-fidelity loop targets.
- **The learned CAD screen is weak.** Fitted leave-one-mission-out on 160 verdicts (11–16 failures),
  it raised the feasible rate of what it kept by only 1 point (88.8→89.9%, 95.0→96.1%, 91.3→92.3%),
  rejecting 11–25% of infeasible designs while keeping 97–100% of feasible ones. The failures depend
  on part-level geometry (RTG mount height, steering actuators) that these 7 features do not see; the
  exact check (~1 s) is the one to use.
- **Cost per design:** fast sim 0.02 s (3 seeds), CAD build and checks 0.6–1.1 s, MuJoCo drive
  2.1–2.3 s on average, export 0.08 s. The full study took 11.6 minutes.

## Check yourself

1. Why does the VAE need the KL term at all? What happens to sampling from N(0, I) without it?
2. The cVAE reaches 100% novelty yet sits *closer* to the training data (lower nn-Ham) than random
   designs do. How can both be true, and which number matters more for "creativity"?
3. Why can `cvae+surrogate` beat `cvae` by a lot when both draw from the same model?
4. What would posterior collapse look like in `model.json` and in the temperature sweep?
5. Why is the Titan row the most honest row in the table?
6. A generated wheel succeeds in simulation. Why should you still not order it from a supplier?
7. Latent optimisation is the best method on Titan and the worst on Atacama. What does that tell you about
   the surrogate on each mission, and what cheap check would have warned you first?
8. Why can few-shot N=50 beat N=100 on total robust success while N=100's generated designs are better?

## Where it can break

- **Conditional generalisation is thin.** The model has seen 10 missions, so 10 points in a
  12-dimensional mission-feature space. Zero-shot results on unseen missions range from strong (Titan,
  latent optimisation 0.77) to total failure (Atacama, 0.00–0.07). You cannot tell in advance which one you
  will get. Budget a few dozen simulations on a new mission and fine-tune (`finetune`) before trusting the
  generator there.
- **Latent optimisation exploits the surrogate.** It finds the designs the surrogate likes most. When the
  surrogate is wrong (unseen mission) it is wrong exactly there. It also trades away diversity.
- **Novelty is cheap here.** There are about 22¹⁰ part combinations, so almost any sample is "new".
  Diversity and nearest-training distance are the more telling metrics.
- **Guidance inherits surrogate error.** The surrogate ranks candidates. Its known blind spots
  (rare failure modes, 2σ coverage below nominal) become the generator's blind spots. Verification
  catches the outcome but not the opportunity cost.
- **Novel wheels are interpolations.** The attribute head is a regression onto existing wheels, so
  new wheels sit inside the real-hardware envelope. They are new parameter combinations, not new
  physics. The surrogate scores them as their parent wheel.
- **CAD-feasible is not buildable.** The CAD checks run on schematic solids placed by the layout. Passing
  them means the layout can be drawn without parts colliding, not that a real rover would work.
- **The simulator is the ceiling.** "Verified" means verified by this reduced-order simulator, not by
  hardware.
